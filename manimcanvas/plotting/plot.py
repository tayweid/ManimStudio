"""plot(): data and statistical models as ordinary mobjects, after flexplot.

    plot("wage ~ educ", df)                  # a scatter and its curve
    plot("wage ~ educ + union | region", df) # coloured by union, a panel per region
    plot("wage ~ 1", df)                     # the distribution of wage
    plot("wage ~ union", df)                 # jittered points, medians, quartiles

    m = smf.ols("wage ~ educ * union + age", df).fit()     # or lm(...)
    plot(m)                                  # the data and the model, chosen for you
    plot(m, "educ + union")                  # the variables you name
    plot(m, kind="partial")                  # each piece of the model, the rest still
    plot(m, "educ", kind="added")            # what is left of both after the controls
    plot(m, kind="diagnostics")              # what the model left over
    plot([small, m], kind="variation")       # what the added terms explain

    p.line.set_color(RED)            # a part, by name
    p.save("wage.svg")               # a still, with no scene
    play(p.line.animate.set_color(RED))   # or animated, in one

What it returns is a VGroup of manimcanvas's own objects (Axes, Dots, Lines),
so everything that positions, styles and animates a mobject works on a
plot and on each of its parts.

The formula and the defaults for data are flexplot's
(github.com/dustinfife/flexplot, its source read 2026-11-28 and
2026-12-24): the first variable after ~ is the x axis, a second is colour,
the first after | is panel columns and the second panel rows; a numeric
variable in a colour or panel slot is cut into three equal-count bins; a
numeric x gets a loess curve, with its band unless there are groups; a
categorical x gets jittered points with each level's median and quartiles,
the levels in order of their medians; an outcome alone is a histogram, or
bars of counts in order of frequency. Each group and each panel gets a
curve of its own.

A model's picture is chosen from the model: which variables it uses, which
are numbers and which categories, and which it lets interact
(`checks.choose`). docs/plot_package_plan.md says what of flexplot is
different here and why.

Like manimcanvas/stills.py, this package imports only the object layer.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from manimcanvas.plotting import checks
from manimcanvas.plotting.data import column_names, need_table, variable
from manimcanvas.plotting.fitted import (
    Fitted, ReadError, Unreadable, _from_anything, read)
from manimcanvas.plotting.formula import FormulaError, parse, parse_right
from manimcanvas.plotting.labels import Names, short
from manimcanvas.plotting.marks import Panel, Plot, compose, group_color
from manimcanvas.plotting.model import Factor, ModelError
from manimcanvas.plotting.pictures import ModelLayer, Picture, around_mean, sheet
from manimcanvas.plotting.stats import METHODS, SPREADS

DATA_KINDS = ("histogram", "strip")
MODEL_KINDS = ("model", "partial", "added", "controls", "residuals", "diagnostics", "qq", "lag",
               "coefficients", "effect", "test", "variation", "mse")
SEVERAL_KINDS = ("model", "added", "coefficients", "effect", "test", "variation")
# Other names for the same things, statsmodels' and R's among them
SAME_KIND = {"hist": "histogram", "resid": "residuals", "residual": "residuals", "coef": "coefficients",
             "coefs": "coefficients", "coefficient": "coefficients", "effects": "effect",
             "avplot": "added", "partial residual": "partial", "qqplot": "qq", "scatter": None,
             "diagnostic": "diagnostics", "r2": "variation"}
SAME_METHOD = {"ols": "lm", "linear": "lm", "lowess": "loess", "logit": "logistic",
               None: None, False: "none"}


# What each picture of a model takes beside its variables. What it does not
# is refused: a picture drawn as if nothing had been asked says that what
# was asked made no difference
_POINTS = ("sample", "point_names")
_LINE = ("se", "level", "jitter", "residuals", "squares", "at") + _POINTS
USES = {
    "model": _LINE + ("prediction", "gap", "mean", "zero", "identity", "means", "unit", "bins"),
    "partial": _LINE + ("mean", "zero"),
    "added": ("se", "level", "residuals", "squares") + _POINTS,
    "controls": _LINE + ("prediction", "gap", "mean", "zero"),
    "residuals": ("method", "se", "level", "bins", "jitter", "means", "unit", "mean") + _POINTS,
    "diagnostics": ("jitter", "means", "sample"),
    "qq": _POINTS,
    "lag": ("method", "se", "level", "unit", "time") + _POINTS,
    "coefficients": ("level",),
    "effect": ("level", "at"),
    "test": ("level",),
    "variation": (),
    "mse": (),
}
TAKES_VARIABLES = ("model", "partial", "added", "controls", "residuals", "coefficients", "effect",
                   "test", "mse")
TAKES_PANELS = ("model", "residuals", "effect")

MANY_NAMES = 60


def _is_formula(value) -> bool:
    return isinstance(value, str) and "~" in value


def _is_table(value) -> bool:
    return not isinstance(value, str) and (bool(column_names(value)) or isinstance(value, dict))


def _several(value) -> list | None:
    """[(name, model)] of a list or a dict of models."""
    if isinstance(value, dict):
        return [(str(name), model) for name, model in value.items()]
    if isinstance(value, (list, tuple)):
        return [(None, model) for model in value]
    return None


def _labelled(models: list, names: Names) -> list:
    """Each model with a name of its own: the one given, else what its
    formula has after ~."""
    named = []
    apart = checks._outcomes_differ(models)
    for i, (name, fitted) in enumerate(models):
        if name is None and apart:
            name = names.of(fitted.outcome)
        if name is None:
            name = (names.terms(fitted.formula.split("~", 1)[1].strip())
                    if fitted.formula and "~" in fitted.formula else f"model {i + 1}")
            name = "the mean" if name == "1" else name
        if name in [n for n, _ in named]:
            name = f"{name} ({i + 1})"
        named.append((name, fitted))
    return named


def _size(plan, width, height):
    """The default size: six by four for one set of axes, and room for
    more where there are more."""
    columns, chosen = max(len(row) for row in plan.frames), width
    rows = len(plan.frames)
    if width is None:
        width = 6.0 if plan.shared and columns <= 2 else {1: 6.0, 2: 9.0}.get(columns, 11.0)
    if height is None:
        height = {1: 4.0}.get(rows, 5.4)
        if rows == 1 and columns >= 2:
            height = min(4.0, max(3.0, 1.1 * width / columns))
        if plan.shared and rows <= 2:
            height = 4.0
        if plan.square and rows == columns == 1:
            width = height = 4.6
        # Room for a line of words to each category
        height = max(height, rows * 0.26 * _most(plan, "y"))
    if chosen is None:
        width = max(width, min(columns * 0.3 * _most(plan, "x"), 16.0))
    return width, height


def _most(plan, axis: str) -> int:
    """The most categories along an axis of any frame."""
    scales = [getattr(frame, axis) for row in plan.frames for frame in row if frame is not None]
    most = max((len(s.levels) for s in scales if s.categorical), default=0)
    if most > MANY_NAMES:
        raise ValueError(f"{most} categories along one axis are more than can be written "
                         f"({MANY_NAMES}): group them, or show another variable")
    return most


def _equation(fitted: Fitted, names: Names) -> str:
    """The fitted line written out."""
    words = f"{checks.scale_words(fitted, names)} ="
    for i, (name, b) in enumerate(zip(fitted.names, fitted.estimates)):
        term = names.coefficient(name)
        alone = name in ("Intercept", "(Intercept)", "const")
        sign = "−" if b < 0 else "+"
        head = f" {'−' if b < 0 else ''}" if i == 0 else f" {sign} "
        words += head + short(abs(b)) + ("" if alone else f" {term}")
    return words


def plot(formula, data=None, *, model=None, kind: str | None = None,
         method: str | None = None, se: bool | None = None, spread: str | None = None,
         bins: int | None = None, jitter=None, level: float | None = 0.95, prediction: bool = False,
         at: dict | None = None, gap=None, residuals: bool = False, squares: bool = False,
         mean: bool = False, zero: bool = False, identity: bool = False, means=None,
         unit: str | None = None, time: str | None = None, sample: int | None = None,
         point_names: str | None = None, most: int = 5, labels: dict | None = None,
         levels: dict | None = None, title: str | None = None, equation: bool = False,
         width: float | None = None, height: float | None = None, seed: int = 0) -> Plot:
    """A plot of data by a flexplot formula, or of a fitted model, as mobjects.

    **Data.** ``plot("y ~ x + g | a + b", data)``: `x` is the axis, `g`
    the colour, `a` panel columns and `b` panel rows; ``y ~ 1`` is the
    outcome alone. A variable is a column or an expression of one
    (``log(gdp)`` puts gdp on a log axis). `data` is anything that gives a
    column by name: a DataFrame, a dict of arrays, a structured array. A
    row missing any value used is left out, and a point's key is its row.

    `method` is the curve through a numeric x: "loess" (the default),
    "lm", "quadratic", "cubic", "logistic" (the default for an outcome of
    two values) or "none". `se` shows its band (by default, for one curve
    and not for several) at `level`. `spread` is what marks a categorical
    x's levels: "quartiles" (the default: the median and quartiles),
    "stdev" or "sterr" (the mean and that much either side), or "mean" (the
    mean and its confidence interval). `bins` is how many groups a numeric
    colour or panel variable is cut into (three), or how many bars a
    histogram has. `kind="strip"` draws an outcome alone as points on the
    vertical axis instead of a histogram. A column whose name has a space
    is ``Q("years of school")``.

    **A model.** ``plot(m)``, for a result of statsmodels or of `lm`,
    chooses the picture from the model's own variables; ``plot(m, "x + g |
    a")`` draws the ones named. Whatever the model uses and the plot does
    not show is averaged over, and the points are adjusted for it: each
    stands at the model's line plus its own residual. `at` holds a
    variable at a value instead, ``at={"educ": 12}``, or for a number
    shown as colours or panels says which, ``at={"educ": [12, 16]}``. A
    slope compared within firms or countries is drawn within them, each
    one's own level taken out (``plot(m, "x")`` leaves it in). A list or a dict of
    models draws each one's line. ``plot("y ~ x", data, model=m)`` draws
    the raw data under any model with ``predict(table)``. `prediction`
    widens the interval to a new observation's, and `gap` marks the
    difference between two groups' lines at an x, ``gap=12``.

    `kind` asks for another picture of a model: "partial" (each
    independent piece of it), "added" (a predictor and the outcome with
    the rest taken out of both), "controls" (before and after them),
    "residuals", "qq", "diagnostics", "lag" (each residual against the one
    before, by `unit` and `time`), "coefficients", "effect" (of one
    variable along another, ``plot(m, "union | educ", kind="effect")``),
    "test", "variation" and "mse".

    **Either.** `residuals` and `squares` draw each point's distance from
    the line and its square, `mean` the outcome's mean, `zero` a line at
    zero and `identity` the 45 degree line. `means` is a number of
    equal-count bins of x whose means to draw, `unit` a column whose rows
    are joined, `sample` how many rows to draw (past 3,000 a sample of
    2,000 is, the fits still made on all of them; 0 draws none), and
    `point_names` a column to name the `most` farthest points by. `jitter`
    is how far points scatter sideways (0.2 of the gap between two levels,
    or False).

    `labels` renames variables and `levels` their levels, or orders them:
    ``labels={"educ": "Years of education"}``, ``levels={"union": {0:
    "no", 1: "yes"}}``, ``levels={"month": ["Jan", "Feb"]}``. `title` goes
    over the plot, and `equation` writes the model out under it.

    The result is centred on the origin, the axes filling `width` by
    `height` frame units with the labels outside them. It is a VGroup, and
    its parts are too: `axes`, `points`, `line` and `lines`, `bands`,
    `bars`, `centres`, `whiskers`, `residuals`, `labels` (`x_title`,
    `y_title`, `x_numbers`, `y_numbers`, `title`) and `legend`; where there are several
    `panels` each has its own. ``p.points.set_color(GREY)`` and
    ``play(FadeIn(p.line))`` work as on any mobject, and ``p.save("p.svg")``
    writes a still.
    """
    if _is_formula(data) and _is_table(formula):
        raise TypeError(f"the formula comes first: plot({data!r}, data)")
    if isinstance(model, str):
        raise TypeError(f"model= takes a fitted model. For a line through the points: "
                        f"method={SAME_METHOD.get(model, model)!r}")
    kind = SAME_KIND.get(kind, kind)
    method = SAME_METHOD.get(method, method)
    if method is not None and method not in METHODS + ("none",):
        raise ValueError(f"method is one of {', '.join(METHODS)} or none, not {method!r}")
    if spread is not None and spread not in SPREADS:
        raise ValueError(f"spread is one of {', '.join(SPREADS)}, not {spread!r}")
    if kind is not None and kind not in DATA_KINDS + MODEL_KINDS:
        raise ValueError(f"kind is one of {', '.join(DATA_KINDS + MODEL_KINDS)}, not {kind!r}")
    _check_values(level, bins, sample, means, most)
    names = Names(labels, levels)
    options = dict(method=method, se=se, spread=spread, bins=bins, jitter=jitter, level=level,
                   seed=seed, prediction=prediction, at=at, gap=gap, residuals=residuals,
                   squares=squares, mean=mean, zero=zero, identity=identity, means=means,
                   unit=unit, sample=sample,
                   point_names=(point_names, most) if point_names else None)
    if isinstance(formula, str):
        if data is None:
            raise TypeError("plot(formula, data) needs the data")
        need_table(data)
        if time is not None:
            raise ValueError("time= orders the residuals of a model: plot(model, kind='lag', "
                             "time=...)")
        plan = (_data_sheet(formula, data, kind, names, options) if model is None else
                _model_over_data(formula, data, model, kind, names, options, equation))
        if equation and model is None:
            raise ValueError("equation= writes out a model: plot(model, equation=True)")
    else:
        if model is not None:
            raise TypeError("plot(formula, data, model=...) takes the formula first")
        if data is None and hasattr(formula, "index") and hasattr(formula, "iloc"):
            some = [*column_names(formula)[:2], "1"] if hasattr(formula, "columns") else [
                getattr(formula, "name", None) or "y", "1"]
            raise TypeError(f"a formula says what to plot of a table: "
                            f"plot('{' ~ '.join(some[:2])}', data)")
        plan, fitted = _model_sheet(formula, data, kind, names, options, at, time)
        if equation:
            _write_equation(plan, fitted, names)
    plan.title = title or ""
    result = compose(plan, *_size(plan, width, height))
    for panel in result.panels:
        # Drawn from the finished axes, so a square is square
        if squares:
            _put(panel, "squares", panel.get_squares())
        if residuals:
            _put(panel, "residuals", panel.get_residuals())
    if len(result.panels) == 1:
        for part in ("squares", "residuals"):
            setattr(result, part, getattr(result.panels[0], part))
    return result


def _check_values(level, bins, sample, means, most) -> None:
    if level is not None and level is not False and not 0 < level < 1:
        raise ValueError(f"level= is a share, such as 0.95, not {level!r}")
    for name, value, least in (("bins", bins, 1), ("sample", sample, 0), ("most", most, 0),
                               ("means", None if means is True else means, 1)):
        if value is not None and value is not False and not (
                isinstance(value, (int, np.integer)) and value >= least):
            raise ValueError(f"{name}= is how many, a whole number from {least} up, not {value!r}")


def _check_uses(kind: str, options: dict, time, predictors, panels) -> None:
    """Refuse what a picture of a model has no use for."""
    checks.only_uses({**options, "time": time}, USES[kind], f"kind={kind!r}")
    if predictors and kind not in TAKES_VARIABLES:
        raise ValueError(f"kind={kind!r} is of the whole model, and takes no variable" + (
            ": give two models" if kind == "variation" else ""))
    if panels and kind not in TAKES_PANELS:
        raise ValueError(f"kind={kind!r} has no panels: name its variables without |")


def _check_labels(names: Names, known, models=()) -> None:
    """Refuse a new name that misses a variable by its capitals. Any other
    that is not here may be another table's: one dictionary can serve every
    plot of a lecture."""
    known = {str(name) for name in known}
    for fitted in models:
        known |= {*fitted.names, *fitted.predictors, str(fitted.outcome)}
    for given, what in ((names.labels, "labels"), (names.levels, "levels"),
                        (names.orders, "levels")):
        near = {name.lower(): name for name in known if name not in given}
        for name in given:
            if name not in known and name.lower() in near:
                raise ValueError(f"{what}= names {name!r}; the variable here is "
                                 f"{near[name.lower()]!r}")


def _write_equation(plan, fitted: Fitted, names: Names) -> None:
    if fitted.estimates is None:
        raise ReadError(f"{fitted.describe()} has no coefficients to write out")
    plan.subtitle = "; ".join(filter(None, [_equation(fitted, names), plan.subtitle]))


def _put(panel, part, group):
    """A late part in its place among the panel's others."""
    if not len(group):
        return
    setattr(panel, part, group)
    before = [name for name in Panel.PARTS[:Panel.PARTS.index(part)]
              if getattr(panel, name) is not None and name != part]
    panel.insert_submobject(len(before), group)


def _data_sheet(formula, data, kind, names, options):
    if kind in MODEL_KINDS:
        raise ValueError(f"kind={kind!r} is a picture of a model: plot(model, kind={kind!r})")
    if options["prediction"] or options["at"] or options["gap"]:
        raise ValueError("prediction=, at= and gap= are for a model's picture")
    parsed = parse(formula, column_names(data))
    _check_labels(names, [*column_names(data), parsed.outcome, *parsed.predictors,
                          *parsed.panels])
    picture = Picture(parsed, data, names=names, kind=kind, **options)
    if options["method"] and picture.kind != "scatter":
        raise ValueError(f"{parsed.text!r}: method= is a curve along a number, and here there is "
                         f"none; spread= says how a category's levels are marked")
    if options["spread"] and picture.kind != "strip":
        raise ValueError(f"{parsed.text!r}: spread= marks the levels of a category, and here "
                         f"there is none; method= is the curve along a number")
    return sheet(picture)


def _model_over_data(formula, data, model, kind, names, options, equation=False):
    """Any model that predicts, over the raw data."""
    if kind not in (None, "model"):
        raise ValueError(f"kind={kind!r} is chosen with the model first: "
                         f"plot(model, kind={kind!r})")
    _check_uses("model", options, None, (), ())
    parsed = parse(formula, column_names(data))
    several = _several(model)
    models = [(name, _predicts(each, data)) for name, each in several or [(None, model)]]
    for _, each in models:
        if each.outcome is not None and checks.same_outcome(
                each.outcome) != checks.same_outcome(parsed.outcome):
            raise ValueError(f"the model predicts {each.outcome}, and the plot shows "
                             f"{parsed.outcome}: plot('{each.outcome} ~ "
                             f"{' + '.join(parsed.predictors) or '1'}', data, model=...)")
    if not parsed.predictors:
        raise ValueError(f"{parsed.text!r}: a model is drawn against a predictor")
    if several:
        models = _labelled(models, names)
        layers = [ModelLayer(f, name, group_color(i)) for i, (name, f) in enumerate(models)]
    else:
        layers = [ModelLayer(models[0][1])]
    for layer in layers:
        layer.fitted = _on_table(layer.fitted, data)
    if len(layers) > 1 and len(parsed.predictors) > 1:
        raise ValueError(f"{parsed.text!r}: the colours tell the models apart; put "
                         f"{parsed.predictors[1]!r} after | to split by it")
    read_ = [layer.fitted for layer in layers]
    _check_labels(names, column_names(data), read_)
    if not any(fitted.has_design for fitted in read_) and (options["prediction"]
                                                           or options["se"]):
        raise ReadError(f"{read_[0].describe()} only predicts, so it has no interval for "
                        f"{'prediction' if options['prediction'] else 'se'}= to draw")
    # An expression on the axis is its scale; in a colour or a panel it is
    # the column it reads, whose values the model is asked at. C(year) is
    # that column too, and says to take each of its values, or those listed
    column_of = lambda name: next(
        (made for made in (_column(name, f, column_names(data)) for f in read_) if made != name),
        name)
    listed = {name for name, values in (
        options["at"].items() if hasattr(options["at"], "items") else ()) if np.ndim(values)}
    split = lambda name: (name if name.startswith("C(") and column_of(name) not in listed
                          else column_of(name))
    parsed = replace(parsed, predictors=tuple(dict.fromkeys(
        name if i == 0 else split(name) for i, name in enumerate(parsed.predictors))),
        panels=tuple(map(split, parsed.panels)))
    shown = [_column(parsed.predictors[0], read_[0], column_names(data)),
             *map(column_of, parsed.predictors[1:] + parsed.panels)]
    still, given = checks.held(read_, options["at"], shown)
    chosen = {name: around_mean(variable(data, name, numeric=True), None, values)
              for name, values in given.items()}
    plan = sheet(Picture(parsed, data, names=names, layers=layers, variables=chosen,
                         **{**options, "at": still}))
    if equation:
        _write_equation(plan, layers[-1].fitted, names)
    return plan


def _predicts(model, data) -> Fitted:
    """A model as the plots read it, or only its predictions where it
    predicts in a way of its own. Drawn over a table it was not fitted to,
    a test set or a later year, it still averages over its own rows."""
    try:
        return read(model, data)
    except Unreadable:
        return _from_anything(model, data, None)
    except ReadError:
        return read(model)


def _on_table(fitted: Fitted, data) -> Fitted:
    """A model that only predicts averages over the table it is drawn on."""
    if fitted.data is None:
        fitted.data = data
    return fitted


def _model_sheet(model, asked, kind, names, options, at, time):
    data = None
    if _is_table(asked) and _several(model) is None or (_is_table(asked) and asked is not None
                                                        and not isinstance(asked, str)):
        data, asked = asked, None
    several = _several(model) if not hasattr(model, "predict") else None
    if several is not None and not several:
        raise ValueError("no models to plot")
    models = [(name, read(each, data)) for name, each in several or [(None, model)]]
    fitted = models[0][1]
    at = dict(at) if hasattr(at, "items") else at
    if fitted.outcome is None or fitted.data is None:
        raise TypeError(
            "plot(model) needs a model that keeps its formula and its data, as lm's and "
            "statsmodels's do; for any other, give the formula to plot: "
            "plot('y ~ x', data, model=model)")
    kind = kind or "model"
    if kind in DATA_KINDS:
        raise ValueError(f"kind={kind!r} is a picture of data: plot('y ~ 1', data, "
                         f"kind={kind!r})")
    predictors, panels = _asked(asked, fitted, kind)
    if asked is not None and len(asked) and not predictors and not panels and fitted.predictors:
        raise ValueError(f"{asked!r} names no variable, and {fitted.describe()} is drawn against "
                         f"one: plot(model, {fitted.predictors[0]!r})")
    _check_uses(kind, options, time, predictors, panels)
    _check_labels(names, column_names(fitted.data), [each for _, each in models])
    if several is not None and len(models) > 1:
        if kind not in SEVERAL_KINDS:
            raise ValueError(f"kind={kind!r} is a picture of one model at a time")
        if kind in ("test", "added") and predictors:
            raise ValueError(f"kind={kind!r} of two models is of all that the larger one adds, "
                             f"and takes no variable")
        models = _labelled(models, names)
        fitted = models[-1][1]
    if kind == "model":
        return _model_itself(models, predictors, panels, names, options), fitted
    if kind in ("coefficients", "test", "variation"):
        made = getattr(checks, kind)(_labelled(models, names), names, options, predictors or None)
        return made, fitted
    if kind == "effect":
        return checks.effect(_labelled(models, names) if several else models, names, options,
                             predictors or None, at, panels), fitted
    if kind == "added" and len(models) > 1:
        return checks.compared_blocks(models, names, options), fitted
    if kind == "residuals":
        return checks.residuals(fitted, names, options, predictors or None, panels), fitted
    if kind == "lag":
        return checks.lag(fitted, names, {**options, "unit": None}, None,
                          options["unit"], time), fitted
    return getattr(checks, kind)(fitted, names, options, predictors or None), fitted


def _asked(asked, fitted, kind) -> tuple[tuple, tuple]:
    """(predictors, panels) of what a user named after a model. The axis
    of the model's own picture may be an expression, np.log(age); anything
    else is the column it reads, or a coefficient, however it is spaced."""
    squeeze = lambda name: "".join(name.split())
    coefficients = {} if kind in ("effect", "controls", "partial") else {
        squeeze(name): name for name in fitted.names}

    def plain(part, panels=False):
        if kind == "model":
            made = [name if i == 0 and not panels else _column(name, fitted)
                    for i, name in enumerate(part)]
        else:
            made = [coefficients.get(squeeze(name)) or _column(name, fitted) for name in part]
        return tuple(dict.fromkeys(made))
    if asked is None:
        return (), ()
    if isinstance(asked, (list, tuple)):
        return plain(tuple(str(name) for name in asked)), ()
    if not isinstance(asked, str):
        raise TypeError("after a model comes what to show, as in plot(model, 'educ + union')")
    known = [*fitted.predictors, *column_names(fitted.data)]
    if _is_formula(asked):
        left, right = asked.split("~", 1)
        if left.strip() and checks.same_outcome(left) != checks.same_outcome(fitted.outcome):
            raise FormulaError(f"{asked!r}: the model's outcome is {fitted.outcome!r}")
        asked = right
    if asked.strip() in fitted.predictors:
        return (asked.strip(),), ()     # whatever is in its name, a column called 1 too
    if squeeze(asked) in coefficients:
        # A coefficient, whatever is in its name
        return plain((coefficients[squeeze(asked)],)), ()
    predictors, panels = parse_right(asked.strip(), asked, known)
    return plain(predictors), plain(panels, True)


def _column(name: str, fitted: Fitted, columns=()) -> str:
    """The predictor that ``C(region)`` or ``np.log(age)`` reads, or the
    column, for a model that does not say what it reads."""
    known = fitted.predictors or columns
    if name in known:
        return name
    try:
        read_by = Factor(name, name).columns
    except ModelError:
        return name
    return read_by[0] if len(read_by) == 1 and read_by[0] in known else name


def _model_itself(models, predictors, panels, names, options):
    fitted = models[-1][1]
    if fitted.residuals is None:
        raise ReadError(f"{fitted.describe()} only predicts: give the formula to plot, "
                        f"plot('y ~ x', data, model=model)")
    if not predictors:
        # What is held at a value is not what is shown
        still = {name for name, value in (options["at"] or {}).items() if np.ndim(value) == 0} \
            if hasattr(options["at"], "items") else set()
        shared = [n for n in fitted.predictors
                  if n not in still and all(n in f.predictors for _, f in models)]
        predictors, panels = checks.choose(fitted, shared or None)
        predictors = tuple(predictors[:1] if len(models) > 1 else predictors)
        among = checks.absorbed(fitted, predictors[0]) if predictors and len(models) == 1 else []
        if among and not any(options[name] for name in (
                "at", "gap", "prediction", "unit", "means", "identity", "mean", "zero",
                "bins")):
            return checks.within(fitted, names, options, predictors[0], among)
        if predictors:
            predictors = (checks.axis_name(fitted, predictors[0]),) + predictors[1:]
        if len(models) > 1:
            panels = ()
    if len(models) > 1:
        if len(predictors) > 1:
            raise ValueError("the colours tell the models apart; put a second variable "
                             "after | to split by it")
        for _, each in models:
            if checks.same_outcome(each.outcome) != checks.same_outcome(fitted.outcome):
                raise ValueError(f"the models have different outcomes: {each.outcome} and "
                                 f"{fitted.outcome}")
        layers = [ModelLayer(f, name, group_color(i)) for i, (name, f) in enumerate(models)]
    else:
        layers = None
    formula = checks.written_formula(fitted.outcome, predictors, panels)
    reads = {name for _, each in models for name in each.predictors}
    shown = [checks.for_model(fitted, name).column for name in formula.predictors + formula.panels]
    if shown and not set(shown) & reads:
        raise ValueError(f"{fitted.describe()} does not use {', '.join(shown)}; to see what it "
                         f"left over against {shown[0]}: plot(model, {shown[0]!r}, "
                         f"kind='residuals')")
    return sheet(checks.model_picture(fitted, formula, options, names, layers))
