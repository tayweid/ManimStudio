"""plot(): a statistical picture as ordinary mobjects.

    p = plot("wage ~ educ", df)      # a scatter with its fitted line
    p.line.set_color(RED)            # a part, by name
    p.save("wage.svg")               # a still, with no scene
    play(p.line.animate.set_color(RED))   # or animated, in one

What it returns is a VGroup of maniml's own objects (Axes, Dots, a Line),
so everything that positions, styles and animates a mobject works on a
plot and on each of its parts. The formula follows flexplot
(plotting/formula.py); the first case built is ``y ~ x`` with numeric
``x`` (docs/plot_package_plan.md has the rest of the list).

Like maniml/stills.py, this package imports only the object layer.
"""

from __future__ import annotations

import numpy as np

from maniml.constants import DOWN, LEFT, ORIGIN, PI
from maniml.plotting import labels as text
from maniml.plotting.formula import Formula, parse
from maniml.plotting.stats import LinearFit, fit_line, nice_ticks

# Colours by maniml's own names' values (constants.py), spelled out so the
# defaults are in one place to restyle
AXIS_COLOR = "#BBBBBB"     # GREY_B, NumberLine's own default
POINT_COLOR = "#FFFFFF"
LINE_COLOR = "#58C4DD"     # BLUE
POINT_RADIUS = 0.05
POINT_OPACITY = 0.8
BAND_OPACITY = 0.2
BAND_SAMPLES = 40


def column(data, name: str) -> np.ndarray:
    """A column of a table by its name: anything that gives one by
    `data[name]` serves, so a pandas DataFrame, a dict of arrays and a
    numpy structured array all do, and pandas is never imported."""
    try:
        values = data[name]
    except (KeyError, IndexError, ValueError, TypeError):
        available = None
        if hasattr(data, "columns"):
            available = list(data.columns)
        elif hasattr(data, "keys"):
            available = list(data.keys())
        elif getattr(getattr(data, "dtype", None), "names", None):
            available = list(data.dtype.names)
        listing = f" (it has {', '.join(map(str, available))})" if available else ""
        raise KeyError(f"the data has no column {name!r}{listing}") from None
    return np.asarray(values)


def _numeric(values: np.ndarray, name: str) -> np.ndarray:
    if values.dtype.kind not in "biuf":
        raise NotImplementedError(
            f"{name!r} is not numeric: plots of categories are not built "
            f"yet (docs/plot_package_plan.md)")
    return values.astype(float)


class Plot:
    """Mixed into a VGroup below; kept apart so the import of VGroup
    stays inside the function that needs it."""


def _plot_class():
    from maniml.mobject.types.vectorized_mobject import VGroup

    global Plot
    if isinstance(Plot, type) and issubclass(Plot, VGroup):
        return Plot

    class Plot(VGroup):
        """A plot: a group whose parts have names.

        ``axes``, ``points``, ``line``, ``band`` and ``labels`` are the
        parts (None for one a plot does not have). Every part and every
        point carries a ``key`` such as ``("point", 12)`` or
        ``("line", None)`` that is the same in two plots of the same
        data, so one plot's parts can be matched to another's.
        """

        def __init__(self, formula: Formula, parts: dict, fit=None,
                     description: str = "", **kwargs):
            order = ("axes", "band", "points", "line", "labels")
            super().__init__(*(parts[name] for name in order if parts.get(name) is not None),
                             **kwargs)
            for name in order:
                setattr(self, name, parts.get(name))
            self.formula = formula
            self.fit = fit
            self.description = description

        def to_svg(self, **options) -> str:
            options.setdefault("title", self.formula.text)
            options.setdefault("description", self.description)
            return super().to_svg(**options)

    return Plot


def _keyed(mobject, *key):
    mobject.key = tuple(key)
    return mobject


def _axes(x: np.ndarray, y: np.ndarray, width: float, height: float):
    from maniml.mobject.coordinate_systems import Axes

    x_ticks = nice_ticks(float(x.min()), float(x.max()))
    y_ticks = nice_ticks(float(y.min()), float(y.max()))
    axes = Axes(
        x_range=x_ticks, y_range=y_ticks, width=width, height=height,
        axis_config=dict(color=AXIS_COLOR, include_tip=False),
    )
    return _keyed(axes, "axes"), x_ticks, y_ticks


def _tick_values(first: float, last: float, step: float) -> np.ndarray:
    return first + step * np.arange(int(round((last - first) / step)) + 1)


def _labels(axes, formula: Formula, x_ticks, y_ticks):
    from maniml.mobject.types.vectorized_mobject import VGroup

    x_first, y_first = x_ticks[0], y_ticks[0]
    x_numbers = VGroup(*(
        _keyed(text.label(text.number(value, x_ticks[2])), "tick", "x", float(value))
        .next_to(axes.c2p(value, y_first), DOWN, buff=0.2)
        for value in _tick_values(*x_ticks)))
    y_numbers = VGroup(*(
        _keyed(text.label(text.number(value, y_ticks[2])), "tick", "y", float(value))
        .next_to(axes.c2p(x_first, value), LEFT, buff=0.2)
        for value in _tick_values(*y_ticks)))
    x_title = _keyed(text.label(formula.predictors[0], text.TITLE_SIZE), "title", "x")
    x_title.next_to(x_numbers, DOWN, buff=0.25)
    x_title.set_x(axes.c2p(0.5 * (x_ticks[0] + x_ticks[1]), y_first)[0])
    y_title = _keyed(text.label(formula.outcome, text.TITLE_SIZE), "title", "y")
    y_title.rotate(PI / 2)
    y_title.next_to(y_numbers, LEFT, buff=0.25)
    y_title.set_y(axes.c2p(x_first, 0.5 * (y_ticks[0] + y_ticks[1]))[1])
    group = VGroup(x_numbers, y_numbers, x_title, y_title)
    group.x_numbers, group.y_numbers = x_numbers, y_numbers
    group.x_title, group.y_title = x_title, y_title
    return _keyed(group, "labels")


def _points(axes, x, y, rows):
    from maniml.mobject.geometry import Dot
    from maniml.mobject.types.vectorized_mobject import VGroup

    dots = VGroup(*(
        _keyed(Dot(axes.c2p(xi, yi), radius=POINT_RADIUS, fill_color=POINT_COLOR,
                   fill_opacity=POINT_OPACITY), "point", int(row))
        for xi, yi, row in zip(x, y, rows)))
    return _keyed(dots, "points")


def _line_and_band(axes, fit: LinearFit, x: np.ndarray, level: float | None):
    from maniml.mobject.geometry import Line
    from maniml.mobject.types.vectorized_mobject import VMobject

    low, high = float(x.min()), float(x.max())
    line = Line(axes.c2p(low, fit.predict(low)), axes.c2p(high, fit.predict(high)),
                stroke_color=LINE_COLOR, stroke_width=4)
    band = None
    if level is not None and fit.n > 2:
        xs = np.linspace(low, high, BAND_SAMPLES)
        lower, upper = fit.mean_interval(xs, level)
        outline = ([axes.c2p(xi, yi) for xi, yi in zip(xs, upper)]
                   + [axes.c2p(xi, yi) for xi, yi in zip(xs[::-1], lower[::-1])])
        band = VMobject(fill_color=LINE_COLOR, fill_opacity=BAND_OPACITY, stroke_width=0)
        band.set_points_as_corners(outline + [outline[0]])
        _keyed(band, "band", None)
    return _keyed(line, "line", None), band


def _describe(formula: Formula, fit: LinearFit) -> str:
    y, x = formula.outcome, formula.predictors[0]
    return (f"Scatter plot of {y} against {x}, {fit.n} points, with the "
            f"least-squares line {y} = {fit.intercept:.3g} + {fit.slope:.3g} × {x}.")


def plot(formula: str, data, *, width: float = 6.0, height: float = 4.0,
         level: float | None = 0.95):
    """A plot of `data` by a flexplot formula, as mobjects.

    ``plot("wage ~ educ", df)`` is the scatter of wage against educ with
    its least-squares line and the 95% band of the line (`level`; None
    for no band). `data` is anything that gives a column by name: a
    DataFrame, a dict of arrays, a structured array. Rows with a missing
    value in either column are left out, and a point's key is its row.

    The result is centred on the origin, `width` by `height` frame units
    of axes with the labels outside them, and is positioned, grouped and
    animated like any other mobject.
    """
    parsed = parse(formula)
    if parsed.panels or len(parsed.predictors) != 1:
        raise NotImplementedError(
            f"{parsed.text!r}: only 'y ~ x' is built so far; groups (+ g), "
            f"panels (| w) and 'y ~ 1' are next (docs/plot_package_plan.md)")
    x_name = parsed.predictors[0]
    x = _numeric(column(data, x_name), x_name)
    y = _numeric(column(data, parsed.outcome), parsed.outcome)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError(f"{x_name!r} and {parsed.outcome!r} are not two columns of one length")
    kept = np.isfinite(x) & np.isfinite(y)
    rows = np.flatnonzero(kept)
    x, y = x[kept], y[kept]
    if len(x) == 0:
        raise ValueError(f"{parsed.text!r}: no rows have both values")

    axes, x_ticks, y_ticks = _axes(x, y, width, height)
    parts = dict(axes=axes, points=_points(axes, x, y, rows),
                 labels=_labels(axes, parsed, x_ticks, y_ticks))
    fit = None
    description = f"Scatter plot of {parsed.outcome} against {x_name}, {len(x)} points."
    if len(x) >= 2 and np.ptp(x) > 0:
        fit = fit_line(x, y)
        parts["line"], parts["band"] = _line_and_band(axes, fit, x, level)
        description = _describe(parsed, fit)
    result = _plot_class()(parsed, parts, fit=fit, description=description)
    result.move_to(ORIGIN)
    return result
