"""plot(): a statistical picture as ordinary mobjects, after flexplot.

    p = plot("wage ~ educ", df)                  # a scatter and its curve
    plot("wage ~ educ + union | region", df)     # coloured by union, a panel per region
    plot("wage ~ 1", df)                         # the distribution of wage
    plot("wage ~ 1", df, kind="strip")           # the same, as points on the vertical
    plot("wage ~ union", df)                     # jittered points, medians, quartiles
    plot("wage ~ educ + union", df, model=m)     # a fitted model's lines over the data
    plot(m)                                      # the same, the formula chosen for you

    p.line.set_color(RED)            # a part, by name
    p.save("wage.svg")               # a still, with no scene
    play(p.line.animate.set_color(RED))   # or animated, in one

What it returns is a VGroup of manimstudio's own objects (Axes, Dots, Lines),
so everything that positions, styles and animates a mobject works on a
plot and on each of its parts.

The formula and the defaults are flexplot's (github.com/dustinfife/flexplot,
its source read 2026-11-28): the first variable after ~ is the x axis, a
second is colour, the first after | is panel columns and the second panel
rows; a numeric variable in a colour or panel slot is cut into three
equal-count bins; a numeric x gets a loess curve, with its band unless
there are groups; a categorical x gets jittered points with each level's
median and quartiles, the levels in order of their medians; an outcome
alone is a histogram, or bars of counts in order of frequency. Each group
and each panel gets a curve of its own. docs/plot_package_plan.md says
what of flexplot is not here.

Like manimstudio/stills.py, this package imports only the object layer.
"""

from __future__ import annotations

import numpy as np

from manimstudio.constants import DOWN, LEFT, ORIGIN, PI, RIGHT, UP
from manimstudio.mobject.coordinate_systems import Axes
from manimstudio.mobject.geometry import Dot, Line
from manimstudio.mobject.types.vectorized_mobject import VGroup, VMobject
from manimstudio.plotting import labels as text
from manimstudio.plotting.data import (
    Variable, binned, column, column_names, is_numeric, like, missing, reorder, variable)
from manimstudio.plotting.formula import Formula, parse
from manimstudio.plotting.model import predictor
from manimstudio.plotting.stats import LinearFit, fit_curve, nice_ticks, spread_of

# The defaults, in one place to restyle. The colours are manimstudio's own
# (constants.py) by value.
AXIS_COLOR = "#BBBBBB"     # GREY_B, NumberLine's own default
POINT_COLOR = "#FFFFFF"
LINE_COLOR = "#58C4DD"     # BLUE
CENTRE_COLOR = "#FC6255"   # RED
# BLUE, RED, GREEN, YELLOW, PURPLE, ORANGE: a group's colour by its level
GROUP_COLORS = ("#58C4DD", "#FC6255", "#83C167", "#FFFF00", "#9A72AC", "#FF862F")
MODEL_COLOR = "#FFFF00"    # YELLOW: a model's line where there are no groups
POINT_RADIUS = 0.05
CENTRE_RADIUS = 0.08
SCATTER_OPACITY = 0.8
STRIP_OPACITY = 0.5
BAND_OPACITY = 0.2
BAR_OPACITY = 0.7
CURVE_SAMPLES = 60
PANEL_GAP = 0.45
JITTER = 0.2               # flexplot's: a fifth of the gap between two levels
DODGE = 0.4                # the width groups share at one level
MAX_PREDICTORS = 2
MAX_PANELS = 2


class Panel(VGroup):
    """One set of axes and what is drawn in it.

    Parts by name, each None where the plot has none: ``axes``,
    ``points``, ``lines`` and ``bands`` (one of each for every group, or
    one in all), ``bars``, ``centres`` and ``whiskers``. ``line`` and
    ``band`` are the one line and band when there is exactly one.
    """

    PARTS = ("axes", "bands", "bars", "points", "whiskers", "lines", "centres")

    def __init__(self, parts: dict, **kwargs):
        super().__init__(*(parts[name] for name in self.PARTS if parts.get(name) is not None),
                         **kwargs)
        for name in self.PARTS:
            setattr(self, name, parts.get(name))
        self.line = self.lines[0] if self.lines is not None and len(self.lines) == 1 else None
        self.band = self.bands[0] if self.bands is not None and len(self.bands) == 1 else None


class Plot(VGroup):
    """A plot: a group whose parts have names.

    ``panels`` holds each set of axes with what is drawn in it (a Panel),
    ``labels`` the tick numbers, the titles and the panels' headings, and
    ``legend`` the key to the colours when there are groups. A plot with
    one panel also has that panel's parts as its own: ``axes``,
    ``points``, ``line``, ``band``, ``lines``, ``bands``, ``bars``,
    ``centres``, ``whiskers``. With several panels reach them through
    ``panels[i]``.

    Every part carries a ``key``, such as ``("point", 12)`` or
    ``("line", "yes")``, that is the same in two plots of the same data,
    so one plot's parts can be matched to another's.
    """

    def __init__(self, formula: Formula, panels: list, labels, legend=None,
                 fits: dict | None = None, description: str = "", **kwargs):
        self.panels = VGroup(*panels)
        self.panels.key = ("panels",)
        super().__init__(*(part for part in (self.panels, labels, legend) if part is not None),
                         **kwargs)
        self.labels = labels
        self.legend = legend
        self.formula = formula
        self.fits = fits or {}
        self.fit = next(iter(self.fits.values())) if len(self.fits) == 1 else None
        self.description = description
        only = panels[0] if len(panels) == 1 else None
        for name in Panel.PARTS + ("line", "band"):
            setattr(self, name, getattr(only, name) if only is not None else None)

    def to_svg(self, **options) -> str:
        options.setdefault("title", self.formula.text)
        options.setdefault("description", self.description)
        return super().to_svg(**options)


def _keyed(mobject, *key):
    mobject.key = tuple(key)
    return mobject


# Scales: what the axes run over, shared by every panel

class _Numeric:
    categorical = False

    def __init__(self, low: float, high: float, from_zero: bool = False):
        if from_zero:
            low = 0.0
        self.low, self.high = float(low), float(high)
        self.fit(5)

    def fit(self, target: int) -> "_Numeric":
        """Choose the ticks for about `target` of them: a short axis in a
        grid of panels takes fewer."""
        self.first, self.last, self.step = nice_ticks(self.low, self.high, target)
        self.range = (self.first, self.last, self.step)
        return self

    def ticks(self):
        count = int(round((self.last - self.first) / self.step)) + 1
        values = self.first + self.step * np.arange(count)
        return [(float(v), text.number(v, self.step)) for v in values]


class _Categories:
    categorical = True

    def __init__(self, levels):
        self.levels = list(levels)
        self.range = (0.5, len(self.levels) + 0.5, 1.0)

    def ticks(self):
        return [(float(i + 1), str(level)) for i, level in enumerate(self.levels)]


def _axes(x_scale, y_scale, width: float, height: float, key: tuple):
    axes = Axes(
        x_range=x_scale.range, y_range=y_scale.range, width=width, height=height,
        axis_config=dict(color=AXIS_COLOR, include_tip=False),
        # A level is a place on the axis, not a mark on it
        x_axis_config=dict(include_ticks=not x_scale.categorical),
    )
    return _keyed(axes, "axes", *key)


def _corners(mobject_points, **style):
    shape = VMobject(**style)
    shape.set_points_as_corners(list(mobject_points))
    return shape


def _curve(axes, xs, ys, color, straight: bool):
    """A fitted line through (xs, ys) in the axes' coordinates."""
    if straight:
        return Line(axes.c2p(xs[0], ys[0]), axes.c2p(xs[-1], ys[-1]),
                    stroke_color=color, stroke_width=4)
    return _corners((axes.c2p(x, y) for x, y in zip(xs, ys)),
                    stroke_color=color, stroke_width=4)


def _band(axes, xs, lower, upper, color):
    outline = ([axes.c2p(x, y) for x, y in zip(xs, upper)]
               + [axes.c2p(x, y) for x, y in zip(xs[::-1], lower[::-1])])
    return _corners(outline + [outline[0]], fill_color=color,
                    fill_opacity=BAND_OPACITY, stroke_width=0)


def _clip(values, scale):
    """A curve's heights kept inside the axes (a band's far end can leave
    the range the data set)."""
    return np.clip(values, scale.first, scale.last)


# What a plot has been asked for, resolved once

class _Spec:
    def __init__(self, formula, data, model, method, se, spread, bins, jitter, level, seed,
                 kind=None):
        self.formula, self.data, self.model = formula, data, model
        if kind not in (None, "histogram", "strip"):
            raise ValueError(f"kind is 'histogram' or 'strip', not {kind!r}")
        self.method, self.spread, self.level = method or "loess", spread, level
        self.jitter = JITTER if jitter is None or jitter is True else float(jitter or 0.0)
        self.rng = np.random.default_rng(seed)
        if len(formula.predictors) > MAX_PREDICTORS or len(formula.panels) > MAX_PANELS:
            raise ValueError(
                f"{formula.text!r}: a plot takes an x and one more variable "
                f"before |, and two after it")
        names = (formula.outcome,) + formula.predictors + formula.panels
        if len(set(names)) != len(names):
            raise ValueError(f"{formula.text!r}: a variable appears twice")

        y = variable(data, formula.outcome)
        x = variable(data, formula.predictors[0]) if formula.predictors else None
        group = (binned(variable(data, formula.predictors[1]), bins)
                 if len(formula.predictors) > 1 else None)
        panels = [binned(variable(data, name), bins) for name in formula.panels]

        used = [v for v in (y, x, group, *panels) if v is not None]
        keep = np.ones(len(column(data, formula.outcome)), dtype=bool)
        for var in used:
            keep &= (var.codes >= 0) if var.categorical else np.isfinite(var.values)
        self.rows = np.flatnonzero(keep)
        if len(self.rows) == 0:
            raise ValueError(f"{formula.text!r}: no rows have every value")
        take = lambda var: None if var is None else var.take(keep)
        self.y, self.x, self.group = take(y), take(x), take(group)
        self.cols = take(panels[0]) if panels else None
        self.panel_rows = take(panels[1]) if len(panels) > 1 else None
        self.kept = keep

        self.alone = self.x is None
        if kind is not None and (not self.alone or self.y.categorical):
            raise ValueError(
                f"{formula.text!r}: kind= chooses the picture of a numeric "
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
            raise NotImplementedError(
                f"{formula.text!r}: {self.y.name!r} is categorical, and plots of a "
                f"categorical outcome against a predictor are not built yet "
                f"(docs/plot_package_plan.md)")
        else:
            self.kind = "strip" if self.x.categorical else "scatter"
        # flexplot shows the band for one curve and not for several
        self.se = (self.group is None) if se is None else bool(se)
        if level is None:
            self.se = False
        self._order_levels()

    def _order_levels(self):
        """flexplot's orders: levels of an outcome alone by how common
        they are, levels of an x by their centre, largest first. A
        variable that has an order of its own keeps it."""
        if self.kind == "counts" and not self.y.ordered:
            counts = np.bincount(self.y.codes, minlength=len(self.y.levels))
            self.y = reorder(self.y, np.argsort(-counts, kind="stable"))
        if self.kind == "strip" and not self.x.ordered:
            centres = [spread_of(self.y.values[self.x.codes == i], self.spread)[0]
                       if (self.x.codes == i).any() else -np.inf
                       for i in range(len(self.x.levels))]
            self.x = reorder(self.x, np.argsort(-np.asarray(centres), kind="stable"))

    def group_levels(self):
        return list(range(len(self.group.levels))) if self.group is not None else [None]

    def group_label(self, g):
        return None if g is None else self.group.levels[g]

    def colour(self, g):
        return LINE_COLOR if g is None else GROUP_COLORS[g % len(GROUP_COLORS)]

    def others(self) -> dict:
        """For a model's predictions: every column the plot does not show,
        held still as flexplot holds it, a number at its mean and anything
        else at its first value."""
        shown = {self.formula.outcome, *self.formula.predictors, *self.formula.panels}
        held = {}
        for name in column_names(self.data):
            if name in shown:
                continue
            values = column(self.data, name)
            if values.ndim != 1 or len(values) != len(self.kept):
                continue
            values = values[self.kept]
            if is_numeric(values) and values.dtype.kind != "b":
                finite = values[np.isfinite(values.astype(float))]
                held[name] = float(finite.mean()) if len(finite) else 0.0
            else:
                present = values[~missing(values)]
                if len(present):
                    held[name] = present[0]
        return held

    def predict(self, x_values, g, col, row) -> np.ndarray:
        """The model's outcome along `x_values`, in one group and panel."""
        count = len(x_values)
        table = {name: np.repeat(np.asarray([value]), count)
                 for name, value in self.others().items()}
        table[self.x.name] = np.asarray(x_values)
        for var, level in ((self.group, g), (self.cols, col), (self.panel_rows, row)):
            if var is not None:
                table[var.name] = np.repeat(np.asarray([var.level_values()[level]]), count)
        return np.asarray(predictor(self.model)(like(self.data, table)), dtype=float)


# One panel of each kind

def _scatter(spec, axes, mask, key, col, row, y_scale, fits):
    x, y = spec.x.values[mask], spec.y.values[mask]
    rows = spec.rows[mask]
    codes = spec.group.codes[mask] if spec.group is not None else None
    dots = VGroup(*(
        _keyed(Dot(axes.c2p(xi, yi), radius=POINT_RADIUS,
                   fill_color=POINT_COLOR if codes is None else spec.colour(codes[i]),
                   fill_opacity=SCATTER_OPACITY), "point", int(rows[i]))
        for i, (xi, yi) in enumerate(zip(x, y))))
    lines, bands = [], []
    for g in spec.group_levels():
        chosen = np.ones(len(x), dtype=bool) if g is None else codes == g
        if chosen.sum() == 0:
            continue
        low, high = float(x[chosen].min()), float(x[chosen].max())
        label = spec.group_label(g)
        if spec.model is not None:
            if high <= low:
                continue
            xs = np.linspace(low, high, CURVE_SAMPLES)
            colour = MODEL_COLOR if g is None else spec.colour(g)
            ys = _clip(spec.predict(xs, g, col, row), y_scale)
            lines.append(_keyed(_curve(axes, xs, ys, colour, False), "line", label, *key))
            continue
        curve = fit_curve(x[chosen], y[chosen], spec.method) if chosen.sum() >= 2 else None
        if curve is None:
            continue
        fits[(label, *key)] = curve
        straight = isinstance(curve, LinearFit)
        xs = np.array([low, high]) if straight else np.linspace(low, high, CURVE_SAMPLES)
        lines.append(_keyed(_curve(axes, xs, _clip(curve.predict(xs), y_scale),
                                   spec.colour(g), straight), "line", label, *key))
        if spec.se and curve.n > 2:
            xs = np.linspace(low, high, CURVE_SAMPLES)
            lower, upper = curve.mean_interval(xs, spec.level)
            if np.any(upper - lower > 0):
                bands.append(_keyed(_band(axes, xs, _clip(lower, y_scale),
                                          _clip(upper, y_scale), spec.colour(g)),
                                    "band", label, *key))
    return dict(points=_keyed(dots, "points", *key),
                lines=_keyed(VGroup(*lines), "lines", *key) if lines else None,
                bands=_keyed(VGroup(*bands), "bands", *key) if bands else None)


def _strip(spec, axes, mask, key, col, row, y_scale, fits):
    y, rows = spec.y.values[mask], spec.rows[mask]
    level_codes = spec.x.codes[mask]
    codes = spec.group.codes[mask] if spec.group is not None else None
    groups = spec.group_levels()
    # Where each group sits within a level's place, and how far its
    # points scatter either side
    offsets = ([0.0] if codes is None
               else np.linspace(-DODGE / 2, DODGE / 2, len(groups)).tolist())
    scatter = spec.jitter if codes is None else spec.jitter / len(groups)
    jitter = spec.rng.uniform(-scatter, scatter, len(y)) if scatter else np.zeros(len(y))

    def place(i):
        return 1 + level_codes[i] + (offsets[codes[i]] if codes is not None else 0.0)

    dots = VGroup(*(
        _keyed(Dot(axes.c2p(place(i) + jitter[i], y[i]), radius=POINT_RADIUS,
                   fill_color=POINT_COLOR if codes is None else spec.colour(codes[i]),
                   fill_opacity=STRIP_OPACITY), "point", int(rows[i]))
        for i in range(len(y))))
    centres, whiskers, lines = [], [], []
    for position, g in enumerate(groups):
        label = spec.group_label(g)
        colour = CENTRE_COLOR if g is None else spec.colour(g)
        joined = []
        for level in range(len(spec.x.levels)):
            chosen = level_codes == level
            if g is not None:
                chosen &= codes == g
            at = 1 + level + offsets[position]
            if spec.model is not None:
                value = spec.predict([spec.x.level_values()[level]], g, col, row)[0]
                joined.append(axes.c2p(at, float(_clip(value, y_scale))))
                continue
            if not chosen.any():
                continue
            centre, low, high = spread_of(y[chosen], spec.spread)
            name = spec.x.levels[level]
            whiskers.append(_keyed(
                Line(axes.c2p(at, low), axes.c2p(at, high), stroke_color=colour,
                     stroke_width=3), "whisker", name, label, *key))
            centres.append(_keyed(
                Dot(axes.c2p(at, centre), radius=CENTRE_RADIUS, fill_color=colour),
                "centre", name, label, *key))
            joined.append(axes.c2p(at, centre))
        # A group's centres are joined level to level; a model's
        # predictions always are
        if len(joined) > 1 and (g is not None or spec.model is not None):
            colour = (MODEL_COLOR if g is None else spec.colour(g))
            lines.append(_keyed(_corners(joined, stroke_color=colour, stroke_width=3),
                                "line", label, *key))
    group = lambda parts, name: _keyed(VGroup(*parts), name, *key) if parts else None
    return dict(points=_keyed(dots, "points", *key), centres=group(centres, "centres"),
                whiskers=group(whiskers, "whiskers"), lines=group(lines, "lines"))


def _bars(axes, lefts, rights, heights, names, key):
    bars = VGroup()
    for left, right, height, name in zip(lefts, rights, heights, names):
        if height <= 0:
            continue
        corners = [axes.c2p(left, 0), axes.c2p(left, height),
                   axes.c2p(right, height), axes.c2p(right, 0), axes.c2p(left, 0)]
        bars.add(_keyed(_corners(corners, fill_color=LINE_COLOR, fill_opacity=BAR_OPACITY,
                                 stroke_color=LINE_COLOR, stroke_width=1),
                        "bar", name, *key))
    return _keyed(bars, "bars", *key)


def _histogram_edges(values: np.ndarray) -> np.ndarray:
    """flexplot's bins: half as many as there are distinct values, and no
    more than thirty."""
    count = int(min(30, max(1, round(len(np.unique(values)) / 2))))
    return np.linspace(values.min(), values.max(), count + 1)


def _panel_counts(spec, mask, edges=None) -> np.ndarray:
    if spec.kind == "histogram":
        return np.histogram(spec.y.values[mask], bins=edges)[0]
    return np.bincount(spec.y.codes[mask], minlength=len(spec.y.levels))


# The whole picture

def _scales(spec, masks):
    """(x scale, y scale, bin edges): the same in every panel."""
    if spec.kind == "histogram":
        edges = _histogram_edges(spec.y.values)
        top = max(_panel_counts(spec, mask, edges).max() for mask in masks)
        return _Numeric(edges[0], edges[-1]), _Numeric(0, max(top, 1), True), edges
    if spec.kind == "counts":
        top = max(_panel_counts(spec, mask).max() for mask in masks)
        return _Categories(spec.y.levels), _Numeric(0, max(top, 1), True), None
    y_scale = _Numeric(spec.y.values.min(), spec.y.values.max())
    if spec.kind == "strip":
        return _Categories(spec.x.levels), y_scale, None
    return _Numeric(spec.x.values.min(), spec.x.values.max()), y_scale, None


def _titles(spec):
    if spec.kind in ("histogram", "counts"):
        return spec.y.name, "count"
    return spec.x.name, spec.y.name


def _labels(spec, grid, x_scale, y_scale):
    """Tick numbers on the outer axes, the two titles, and a heading for
    each column and row of panels."""
    parts = dict(x_numbers=VGroup(), y_numbers=VGroup(), strips=VGroup())
    bottom, last = len(grid) - 1, len(grid[0]) - 1
    for c, panel in enumerate(grid[bottom]):
        for value, name in x_scale.ticks():
            if not name:
                continue
            parts["x_numbers"].add(
                _keyed(text.label(name), "tick", "x", value if not x_scale.categorical else name, c)
                .next_to(panel.axes.c2p(value, y_scale.first), DOWN, buff=0.2))
    for r, row in enumerate(grid):
        for value, name in y_scale.ticks():
            parts["y_numbers"].add(
                _keyed(text.label(name), "tick", "y", value, r)
                .next_to(row[0].axes.c2p(x_scale.range[0], value), LEFT, buff=0.2))
    left = grid[0][0].axes.c2p(x_scale.range[0], y_scale.first)
    right = grid[bottom][last].axes.c2p(x_scale.range[1], y_scale.last)
    lower = grid[bottom][0].axes.c2p(x_scale.range[0], y_scale.first)
    upper = grid[0][0].axes.c2p(x_scale.range[0], y_scale.last)
    x_name, y_name = _titles(spec)
    x_title = None
    if x_name:
        x_title = _keyed(text.label(x_name, text.TITLE_SIZE), "title", "x")
        x_title.next_to(parts["x_numbers"], DOWN, buff=0.25).set_x(0.5 * (left[0] + right[0]))
    y_title = _keyed(text.label(y_name, text.TITLE_SIZE), "title", "y").rotate(PI / 2)
    y_title.next_to(parts["y_numbers"], LEFT, buff=0.25).set_y(0.5 * (lower[1] + upper[1]))
    if spec.cols is not None:
        for c, panel in enumerate(grid[0]):
            level = spec.cols.levels[c]
            heading = _keyed(text.label(f"{spec.cols.name}: {level}"), "strip", "col", level)
            parts["strips"].add(heading.next_to(panel.axes, UP, buff=0.15))
    if spec.panel_rows is not None:
        for r, row in enumerate(grid):
            level = spec.panel_rows.levels[r]
            heading = _keyed(text.label(f"{spec.panel_rows.name}: {level}"),
                             "strip", "row", level).rotate(-PI / 2)
            parts["strips"].add(heading.next_to(row[last].axes, RIGHT, buff=0.15))
    group = VGroup(*(part for part in (parts["x_numbers"], parts["y_numbers"], x_title,
                                       y_title, parts["strips"])
                     if part is not None and (part in (x_title, y_title) or len(part))))
    group.x_numbers, group.y_numbers = parts["x_numbers"], parts["y_numbers"]
    group.x_title, group.y_title = x_title, y_title
    group.strips = parts["strips"] if len(parts["strips"]) else None
    return _keyed(group, "labels")


def _legend(spec, beside: list):
    if spec.group is None:
        return None
    title = _keyed(text.label(spec.group.name), "legend", "title")
    entries = VGroup(title)
    for g, level in enumerate(spec.group.levels):
        swatch = Dot(radius=0.07, fill_color=spec.colour(g))
        name = text.label(str(level)).next_to(swatch, RIGHT, buff=0.15)
        entries.add(_keyed(VGroup(swatch, name), "legend", level))
    entries.arrange(DOWN, aligned_edge=LEFT, buff=0.15)
    # Beside everything drawn so far, level with the top of the axes
    right = max(part.get_right()[0] for part in beside)
    top = max(part.get_top()[1] for part in beside[:-1])
    entries.move_to([right + 0.4, top, 0], aligned_edge=UP + LEFT)
    return _keyed(entries, "legend")


def _describe(spec, fits) -> str:
    n = len(spec.rows)
    y = spec.y.name
    if spec.kind == "histogram":
        text_ = f"Histogram of {y}, {n} values"
    elif spec.kind == "counts":
        text_ = f"Bar chart of the counts of {y}, {n} values"
    elif spec.kind == "strip" and spec.alone:
        centre = {"quartiles": "median and quartiles", "stdev": "mean and standard deviation",
                  "sterr": "mean and standard error"}[spec.spread]
        text_ = f"Strip plot of {y}, {n} points, with its {centre}"
    elif spec.kind == "strip":
        centre = {"quartiles": "median and quartiles", "stdev": "mean and standard deviation",
                  "sterr": "mean and standard error"}[spec.spread]
        text_ = (f"{y} at each level of {spec.x.name}, {n} points, with each "
                 f"level's {centre}")
    else:
        text_ = f"Scatter plot of {y} against {spec.x.name}, {n} points"
        fit = next(iter(fits.values())) if len(fits) == 1 else None
        if isinstance(fit, LinearFit):
            text_ += (f", with the least-squares line {y} = {fit.intercept:.3g} + "
                      f"{fit.slope:.3g} × {spec.x.name}")
        elif spec.model is None and fits:
            curve = {"loess": "loess curve", "lm": "least-squares line",
                     "quadratic": "quadratic curve", "cubic": "cubic curve"}[spec.method]
            text_ += (f", with a {curve}" if len(fits) == 1
                      else f", with a {curve} for each group")
    if spec.model is not None:
        text_ += ", with a fitted model's predictions"
    if spec.group is not None:
        text_ += f", coloured by {spec.group.name}"
    panels = [v.name for v in (spec.cols, spec.panel_rows) if v is not None]
    if panels:
        text_ += f", in panels by {' and '.join(panels)}"
    return text_ + "."


def _model_formula(model, data) -> str:
    """The plot a model gets when none is named, by flexplot's choice:
    numeric predictors first and then the categorical ones with the most
    levels; the first on the x axis, the next two as panels and a fourth
    as colour."""
    names = list(getattr(model, "predictors", []) or [])
    outcome = getattr(model, "outcome", None)
    if not names or outcome is None:
        raise TypeError(
            "plot(model) needs a model that names its outcome and predictors, "
            "as lm() does; for any other, give the formula to plot: "
            "plot('y ~ x', data, model=model)")
    def score(name):
        var = variable(data, name)
        return len(var.levels) if var.categorical else 1000
    ranked = sorted(names, key=lambda name: -score(name))[:4]
    axis = [ranked[0]] + ranked[3:4]
    formula = f"{outcome} ~ {' + '.join(axis)}"
    if len(ranked) > 1:
        formula += " | " + " + ".join(ranked[1:3])
    return formula


def plot(formula, data=None, *, model=None, method: str | None = None,
         se: bool | None = None, spread: str = "quartiles", bins: int = 3,
         jitter=None, kind: str | None = None, width: float = 6.0,
         height: float = 4.0, level: float | None = 0.95, seed: int = 0) -> Plot:
    """A plot of `data` by a flexplot formula, as mobjects.

    ``y ~ x + g | a + b``: `x` is the axis, `g` the colour, `a` panel
    columns and `b` panel rows; ``y ~ 1`` is the outcome alone. `data` is
    anything that gives a column by name: a DataFrame, a dict of arrays,
    a structured array. A row missing any value used is left out, and a
    point's key is its row.

    `method` is the curve through a numeric x: "loess" (the default),
    "lm", "quadratic" or "cubic". `se` shows its band (by default, for
    one curve and not for several) at `level`. `spread` is what marks a
    categorical x's levels: "quartiles" (the median and quartiles),
    "stdev" or "sterr" (the mean and that much either side). `bins` is
    how many groups a numeric colour or panel variable is cut into, and
    `jitter` how far points scatter sideways at a level (0.2, or False).

    `kind` chooses the picture of a numeric outcome alone: "histogram"
    (the default) or "strip", the points themselves on the vertical axis,
    jittered sideways, with their median and quartiles. The strip keeps
    the outcome where ``y ~ x`` has it, on the same scale and with the
    same keys, so one can be animated into the other.

    `model` is a fitted model to draw in place of the curve: anything
    with ``predict(table)``, or a function of a table. Columns the plot
    does not show are held at their mean, or their first value.
    ``plot(model)`` alone, for a model from `lm`, chooses the formula.

    The result is centred on the origin, the axes filling `width` by
    `height` frame units with the labels outside them.
    """
    if not isinstance(formula, str):
        if data is not None and model is not None:
            raise TypeError("plot(formula, data, model=...) takes the formula first")
        model, data = formula, data if data is not None else getattr(formula, "data", None)
        if data is None:
            raise TypeError("plot(model) needs the model's data: plot(model, data)")
        formula = _model_formula(model, data)
    if data is None:
        raise TypeError("plot(formula, data) needs the data")
    parsed = parse(formula)
    spec = _Spec(parsed, data, model, method, se, spread, bins, jitter, level, seed, kind)
    if spec.model is not None and spec.alone:
        raise ValueError(f"{parsed.text!r}: a model is drawn against a predictor")

    col_levels = range(len(spec.cols.levels)) if spec.cols is not None else [None]
    row_levels = range(len(spec.panel_rows.levels)) if spec.panel_rows is not None else [None]
    def mask_of(col, row):
        mask = np.ones(len(spec.rows), dtype=bool)
        if col is not None:
            mask &= spec.cols.codes == col
        if row is not None:
            mask &= spec.panel_rows.codes == row
        return mask
    cells = [[(col, row, mask_of(col, row)) for col in col_levels] for row in row_levels]
    x_scale, y_scale, edges = _scales(spec, [cell[2] for line in cells for cell in line])

    n_cols, n_rows = len(cells[0]), len(cells)
    panel_width = (width - PANEL_GAP * (n_cols - 1)) / n_cols
    panel_height = (height - PANEL_GAP * (n_rows - 1)) / n_rows
    if panel_width <= 0.5 or panel_height <= 0.5:
        raise ValueError("too many panels for this width and height: give more of either")

    for scale, length in ((x_scale, panel_width), (y_scale, panel_height)):
        if not scale.categorical:
            scale.fit(int(np.clip(round(length * 1.3), 2, 6)))

    fits: dict = {}
    grid = []
    for r, line in enumerate(cells):
        built = []
        for c, (col, row, mask) in enumerate(line):
            key = tuple(var.levels[i] for var, i in ((spec.cols, col), (spec.panel_rows, row))
                        if var is not None)
            axes = _axes(x_scale, y_scale, panel_width, panel_height, key)
            if spec.kind == "scatter":
                parts = _scatter(spec, axes, mask, key, col, row, y_scale, fits)
            elif spec.kind == "strip":
                parts = _strip(spec, axes, mask, key, col, row, y_scale, fits)
            elif spec.kind == "histogram":
                counts = _panel_counts(spec, mask, edges)
                parts = dict(bars=_bars(axes, edges[:-1], edges[1:], counts,
                                        range(len(counts)), key))
            else:
                counts = _panel_counts(spec, mask)
                places = np.arange(1, len(counts) + 1)
                parts = dict(bars=_bars(axes, places - 0.35, places + 0.35, counts,
                                        spec.y.levels, key))
            panel = _keyed(Panel(dict(parts, axes=axes)), "panel", *key)
            panel.shift(np.array([c * (panel_width + PANEL_GAP),
                                  -r * (panel_height + PANEL_GAP), 0.0]) - axes.get_center())
            built.append(panel)
        grid.append(built)

    labels = _labels(spec, grid, x_scale, y_scale)
    panels = [panel for line in grid for panel in line]
    legend = _legend(spec, [*panels, labels])
    result = Plot(parsed, panels, labels, legend, fits, _describe(spec, fits))
    result.move_to(ORIGIN)
    return result
